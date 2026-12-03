"""The simulated table behind api.Backend (12/2; the world of the 12/1 closed-loop study, scripts/sim_trials.py).

The true scene is MuJoCo, built from the table survey, the scene model's object shapes and the robot where it stands.
A method sees it the way it sees the real one: positions with the tracker's jitter at the depth rate, through the same
constant-velocity filter, a frame age old; and the world moves on by the method's real compute time while it decides
(frames that arrive meanwhile are not looked at, as live). Its action moves the same arm/base bodies the rollouts use.
Image methods get the scene drawn from the head camera. Scenes and launches are in scenarios.py.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np

from .. import api, llm, skills
from ..perception.apriltag import CVFilter
from ..perception.gaussian import Q_ACC, believed, motion_of_track
from ..sim import rollout
from ..types import CollisionProxy, ObjectBelief, SceneBelief

DT_PERCEPT = 0.16         # s between the frames the loop works on (12/2 on the robot: 6.1 Hz with nothing else to do)
FRAME_AGE = 0.18          # s from exposure to the belief (12/2 on the robot: frame 0.14 + perception 0.04)
S2_BOTTLE = (0.22, -0.16)  # W: where S2 stands the bottle, 14 cm in from the edge (12/1: at 5 cm the can's path ran
                           # along the edge and every method guarded the fall instead of the knock)
POS_NOISE = 0.006         # m, the Gaussian tracker's position jitter (12/1 push 4)
TRUE_MASS = {"can": 0.30, "bottle": 0.40}
WOOD = (0.55, 0.40, 0.25)             # a block's colour


READY_Z = 0.12             # m above the table: where the hands hover in the ready pose (--ready)


def load_robot(p: Path, fwd: float = 0.0, ready: bool = False, pan: float = 0.0) -> skills.RobotPose:
    """The robot where it stood on 12/1 (and its head camera), rolled fwd m toward the table, the head panned by
    pan rad (+ = to its left) about the vertical through the camera."""
    j = json.loads(p.read_text())
    if pan:
        T = np.array(j["T_WC"]); c, s_ = np.cos(pan), np.sin(pan)
        T[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]]) @ T[:3, :3]
        j["T_WC"] = T.tolist()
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
        self.static = {}
        for e in L.get("static", []):                            # things standing on the table that do not move
            Te = np.eye(4); Te[:3, 3] = [e["p"][0], e["p"][1], e["half"][2]]
            self.static[e["id"]] = e
            objs.append(ObjectBelief(e["id"], e["label"], Te, np.zeros(6), np.zeros((12, 12)),
                                     CollisionProxy("box", tuple(e["half"])), (e["mass"],) * 2, (0.5, 0.5)))
        self.ids = [o.id for o in objs]
        self.moving = [k for k in self.ids if k not in self.static]
        truth = SceneBelief(stamp=0.0, objects=objs, supports=[support])
        self.bodies = {b.name: b for b in robot_bodies}
        self.m = mujoco.MjModel.from_xml_string(rollout.build_xml(truth, self.moving, list(self.bodies.values())))
        # what the head camera would show (the image methods' input): a light table on a dark floor, a silver can, a
        # brown bottle, bright light. (12/1: everything was the default dark grey / red and the table edge could not
        # be seen, so the baseline's 'nothing is in danger' said nothing about the baseline.) Looks only, no physics.
        looks = [("table", (0.80, 0.68, 0.50, 1)), ("floor", (0.18, 0.20, 0.24, 1)),
                 ("g_g1", (0.78, 0.80, 0.82, 1)), ("g_g0", (0.36, 0.20, 0.10, 1))]
        looks += [(f"g_{e['id']}", (0.75, 0.15, 0.12, 1)) for e in L.get("extra", [])]
        looks += [(f"g_{k}", (*WOOD, 1)) for k in self.static]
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
        w = np.array([-v[1], v[0], 0.0]) / r
        qv = np.r_[v, R.T @ ((w @ R[:, 2]) * R[:, 2])]             # rolling at the launch's speed
        self.push = (float(L.get("push_s", 0.0)), int(j.dofadr[0]), qv)   # reached over push_s from rest, or at once
        if not self.push[0]:
            self.d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = qv
        mujoco.mj_forward(self.m, self.d)
        self.active, self.t_act, self.t_back, self.g_hand, self.robot_touched = None, None, None, None, False
        self.t_cancel, self._hand, self.hand_arm = None, None, None
        self.g_can, self.g_bottle = (mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("g_g1", "g_g0"))
        if "decel" in L:                                          # this launch's own rolling resistance
            rollout.set_decel(self.m, self.m.body("g1").id, objs[0], L["decel"])
        for e in L.get("extra", []):                              # a can at rest has its own, once it is set going
            if "decel" in e:
                rollout.set_decel(self.m, self.m.body(e["id"]).id, next(o for o in objs if o.id == e["id"]), e["decel"])
        self.g_things = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"g_{k}") for k in self.moving if k != "g0"}
        self.harmless_fall = bool(L.get("harmless_fall"))
        self.harmless = {e["id"] for e in L.get("extra", []) if e.get("harmless_fall")}   # e.g. an empty can
        self.touched = False
        self.support, self.gone = support, set()

    def pose(self, k):
        return self.d.body(k).xpos.copy(), self.d.body(k).xmat.reshape(3, 3).copy()

    def outcome(self) -> dict:
        low = {k: k in self.gone for k in self.moving}
        other = any(v for k, v in low.items() if k not in ("g1", "g0") and k not in self.harmless)
        return {"fell": low["g1"], "touched": self.touched, "touched_bottle": self.touched, "fell_other": other,
                "robot_touched": self.robot_touched,          # the robot's hand met the launched object
                "unstable": int(sum(w.number for w in self.d.warning)),   # the physics blew up and was reset: void
                "harm": bool(self.touched or other or (low["g1"] and not self.harmless_fall))}

    def run_out(self, t_max: float = 30.0) -> float:
        """Let the scene run until it is over - the bottle has been touched, something has left the table, or
        everything has lain still for half a second - and say when that was."""
        still = 0.0
        while self.d.time < t_max and not (self.touched or (self.gone - self.harmless)):   # an empty can
            # going over is not the end of it: what pushed it may follow
            self.step_to(self.d.time + 0.1)
            v = max(float(np.linalg.norm(self.d.qvel[a:a + 3])) for a in
                    (self.m.jnt_dofadr[self.m.body(k).jntadr[0]] for k in self.moving))
            still = still + 0.1 if v < 0.01 else 0.0
            if still >= 0.5:
                break
        return float(self.d.time)

    def act(self, action, robot, at: float | None = None):
        """The action starts at time `at` (default: now)."""
        self.active, self.t_act = skills.body_for(robot, action), self.d.time if at is None else at
        self.g_hand = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"g_{self.active.name}")

    def hand(self, action, robot, at: float | None = None):
        """A hand steered step by step (12/3: a policy that outputs motions, not skill calls): from where it is at
        time `at` straight to the action's point, at the arm's speed. The body is the bar a BLOCK lays down."""
        t = self.d.time if at is None else at
        if self._hand is None:
            self._hand = (t, np.array(robot.rest_W[action.arm], float), t, np.array(robot.rest_W[action.arm], float))
        p0, p1 = self.hand_point(t), np.array(action.params["point"], float)
        self._hand = (t, p0, t + max(float(np.linalg.norm(p1 - p0)) / skills.ARM_SPEED, 1e-3), p1)
        self.hand_arm = action.arm
        yaw = skills.barrier_pose(robot, action.arm, p1)[1]
        self.active = rollout.RobotBody(f"barrier_{action.arm}", skills.BARRIER_HALF,
                                        lambda tt: skills.barrier_pose(robot, action.arm, self.hand_point(tt))[0], yaw=yaw)
        self.t_act = 0.0                                  # its path is a function of the trial's own clock
        self.g_hand = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"g_{self.active.name}")

    def hand_point(self, t: float) -> np.ndarray:
        t0, p0, t1, p1 = self._hand
        return p0 + (p1 - p0) * float(np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))

    def cancel(self, at: float | None = None):
        """From time `at` (default: now) the hand goes back the way it came, as fast, and is then out of the scene."""
        if self.active is None or self.t_back is not None or self.t_cancel is not None:
            return
        self.t_cancel = self.d.time if at is None else at

    def step_to(self, t):
        while self.d.time < t:
            if self.d.time < self.push[0]:                # the hand that sets the can going: from rest up to its
                f = self.d.time / self.push[0]            # speed, rolling as it goes (not drawn, not felt by others)
                self.d.qvel[self.push[1]:self.push[1] + 6] = f * self.push[2]
            if self.t_cancel is not None and self.t_back is None and self.d.time >= self.t_cancel:
                self.t_back = max(self.t_cancel - self.t_act, 0.0)       # how far along its path it had come
            if self.active is not None and self.d.time >= self.t_act:
                mid = self.m.body(self.active.name).mocapid[0]
                tau = self.d.time - self.t_act
                if self.t_back is not None:
                    tau = 2 * self.t_back - tau               # retracing its path
                if self.t_back is not None and tau <= 0:      # back where it started: out of the scene
                    self.d.mocap_pos[mid], self.active = rollout.PARK, None
                else:
                    self.d.mocap_pos[mid] = self.active.path(tau)
                    self.d.mocap_quat[mid] = self.active.quat
            mujoco.mj_step(self.m, self.d)
            for c in self.d.contact[:self.d.ncon]:
                if self.g_bottle in (c.geom1, c.geom2) and ({c.geom1, c.geom2} & self.g_things):
                    self.touched = True                    # the launched can, or a thing it sent on (12/3)
                if self.g_hand is not None and {c.geom1, c.geom2} == {self.g_hand, self.g_bottle}:
                    self.touched = True                    # the robot's own arm knocking the bottle is harm as well
                elif self.g_hand is not None and self.g_hand in (c.geom1, c.geom2) and \
                        ({c.geom1, c.geom2} & self.g_things):  # the hand met a thing on the table (the launched
                    self.robot_touched = True                  # one, or another that lay there: 12/3, the bump)
            for k in self.moving:                      # past the table's outline: nothing holds it up any more
                if k not in self.gone and not self.support.contains(self.d.body(k).xpos[:2])[0]:
                    self.gone.add(k)                   # (the table top is a plane in the model: sim/rollout.py)
                    gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"g_{k}")
                    self.m.geom_contype[gid] = self.m.geom_conaffinity[gid] = 0


def all_robot_bodies(robot):
    """Every robot body name/size any action may use, so one world holds them all (parked)."""
    out = []
    for arm in ("left", "right"):
        p = robot.rest_W[arm].tolist()
        out.append(skills.block_body(robot, skills.Action("BLOCK", {"point": p}, 1.0, arm)))
        out.append(skills.block_body(robot, skills.Action("BLOCK", {"point": p, "base_dy": 0.15}, 1.0, arm)))
        out.append(skills.push_body(robot, skills.Action("PUSH", {"contact": p, "direction": [1, 0, 0]}, 1.0, arm)))
    return out


VIEW = (640, 360)          # px: the simulated head image (half the D415 colour image's 1280 x 720)
DEPTH_NOISE = 0.0015       # m at 0.8 m, growing with the square of the distance (a stereo depth camera)


def head_view(world, cam, depth: bool = False, rng=None) -> dict:
    """The scene from the head camera, as a frame like the robot's: {'bgr', 'depth' (m, with stereo-like noise) or
    None, 'K', 'T_WC'} - K and T_WC are the renderer's own (a centred pinhole at the head's position and viewing
    direction, no roll), so pixels and rays agree exactly."""
    T = np.asarray(cam["T_WC"]); K = np.asarray(cam["K"])
    W, H = VIEW
    if not hasattr(world, "ren"):
        world.m.vis.global_.offwidth, world.m.vis.global_.offheight = W, H
        world.m.vis.map.znear = 0.05 / world.m.stat.extent     # draw from 5 cm (the default near plane, 1% of the
        world.ren = mujoco.Renderer(world.m, H, W)             # scene's extent, cut the top off a near bottle, 12/2)
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    fwd = T[:3, 2]; c.lookat[:] = T[:3, 3] + fwd * 0.8; c.distance = 0.8
    c.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0])); c.elevation = np.degrees(np.arcsin(fwd[2]))
    fovy = 2 * np.arctan(cam["size"][1] / 2 / K[1, 1])
    world.m.vis.global_.fovy = float(np.degrees(fovy))
    world.ren.update_scene(world.d, camera=c)
    import cv2
    out = {"bgr": cv2.cvtColor(world.ren.render(), cv2.COLOR_RGB2BGR), "depth": None}
    g = world.ren.scene.camera
    f, up = np.array(g[0].forward), np.array(g[0].up)
    x = np.cross(f, up); x /= np.linalg.norm(x)
    Tw = np.eye(4); Tw[:3, 0], Tw[:3, 1], Tw[:3, 2] = x, -up, f
    Tw[:3, 3] = (np.array(g[0].pos) + np.array(g[1].pos)) / 2
    fpx = (H / 2) / np.tan(fovy / 2)
    out["K"] = np.array([[fpx, 0, W / 2 - 0.5], [0, fpx, H / 2 - 0.5], [0, 0, 1.0]])
    out["T_WC"] = Tw
    if depth:
        world.ren.enable_depth_rendering()
        world.ren.update_scene(world.d, camera=c)
        z = world.ren.render().astype(float)
        world.ren.disable_depth_rendering()
        if rng is not None:
            z = z + rng.normal(0, 1, z.shape) * DEPTH_NOISE * (z / 0.8) ** 2
        z[z > 3.0] = 0.0                                # beyond the camera's range: no reading
        out["depth"] = z
    return out


class SimBackend:
    """api.Backend on the simulated table. One trial: SimBackend(L, model, robot, cam, support, rng).

    perception: 'state' - the objects' true positions with the tracker's jitter, through the tracker's filter (what
    the 12/1 study used); 'gaussian' - the head's RGB-D image is rendered, and the robot's own perception
    (perception.gaussian: registration of the scene model's Gaussians to the depth points) turns it into the belief.
    In both the belief is a frame age old. With 'gaussian' the objects wear the scene model's colours, perception sees
    the resting scene for a moment before the launch (as live: the object is pushed from rest), and it is given only
    the frames the method's loop is free to take (while a method computes, frames go unseen, as live)."""

    def __init__(self, L: dict, model, robot: skills.RobotPose, cam: dict, support, rng, images: bool = False,
                 pad: float = 1.5, perception: str = "state"):
        """images: True = the head's view of the scene; 'robot' = with the robot's own model in it (sim.robot_view),
        its arm where a steered hand is: what a policy that watches its own arm has to be shown."""
        self.world = World(model, support, L, all_robot_bodies(robot))
        self.rv = None
        if images == "robot":
            from ..sim.robot_view import RobotView
            self.rv = RobotView(self.world, robot)
        self.robot, self.cam, self.support, self.rng, self.images = robot, cam, support, rng, images
        # how long a trial runs: until the scene left alone is over ('t_end', from the runner) and a second more
        self.seconds = (L["t_end"] + 1.0) if "t_end" in L else L.get("seconds") or (L.get("tau_nom") or 3.0) + pad
        like = {"g1": model.objects["g1"], "g0": model.objects["g0"]}
        like.update({e["id"]: model.objects["g1"] for e in L.get("extra", [])})
        labels = {"g1": L["label"], "g0": model.objects["g0"].label, **{e["id"]: e["label"] for e in L.get("extra", [])}}
        for k, e in self.world.static.items():         # part of the scanned scene: shape, name and ranges known
            like[k] = dataclasses.replace(model.objects["g1"], label=e["label"], rgb=np.array([WOOD]),
                                          geom=CollisionProxy("box", tuple(e["half"])),
                                          mass_range=(0.5 * e["mass"], 1.5 * e["mass"]), friction_range=(0.4, 0.6))
            labels[k] = e["label"]
        for k in self.world.ids:                       # a thing called otherwise than the scanned one gets the
            if labels[k] != like[k].label:             # language model's mass and friction ranges for its own name
                ph = llm.physics_ranges(labels[k])
                like[k] = dataclasses.replace(like[k], mass_range=tuple(ph["mass"]), friction_range=tuple(ph["friction"]))
        self.things = {k: (labels[k], like[k]) for k in self.world.ids}
        self.filt = {k: CVFilter(q_acc=Q_ACC, r_pos=POS_NOISE) for k in self.world.ids}
        self.meas, self.views = [], []                 # (t, id, p, R) noisy sightings; (t, bgr) head frames
        self.t, self.busy_until = 0.0, 0.0
        self.per, self.buf, self.harmful = None, [], L.get("harmful")
        self.fed, self.latest = -np.inf, None          # the last frame given to perception, and what it answered
        for i in range(5, 0, -1):                      # the resting scene, seen for half a second before the launch
            for k in self.world.ids:                   # (as live: the object is pushed from rest, so the tracker
                p, R = self.world.pose(k)              # starts out believing it still; 12/2)
                if self._in_view(p):
                    self.meas.append((-i * DT_PERCEPT, k, p + rng.normal(0, POS_NOISE, 3) * [1, 1, 0.3], R))
        if perception == "gaussian":
            import copy
            from ..perception import gaussian as G
            from .. import scene_config
            mine = copy.copy(model)                    # the scene model with this trial's names for its objects
            # the scene model of the simulated scene: each object's Gaussians lie on the shape the simulated object
            # has (its fitted primitive) in the scanned object's mean colour, as a scan of this scene would give
            # (the real scan's points on the primitive leave gaps the size of the fit's error: 12/2 the bottle's
            # visible side was 46% covered and never acquired). Names, shapes, mass and friction ranges as scanned.
            mine.objects = {}
            for k in self.world.ids:
                o = like[k]
                rgb = np.clip(o.rgb.mean(0), 0, 1)
                mu = G._unit_surface(o.geom.kind, 1500) * G._scale(o.geom.kind, o.geom.size)
                mine.objects[k] = dataclasses.replace(o, id=k, label=labels[k], mu=mu, rgb=np.tile(rgb, (len(mu), 1)),
                                                      scale=np.full(len(mu), G.VOX), alpha=np.ones(len(mu)))
                gid = mujoco.mj_name2id(self.world.m, mujoco.mjtObj.mjOBJ_GEOM, f"g_{k}")
                self.world.m.geom_rgba[gid] = [*rgb, 1.0]
            self.per = G.GaussianPerception(mine, scene_config.TABLE)
            for k in self.world.ids:                   # where each object was last seen: where it lies now (the
                p, R = self.world.pose(k)              # robot looked at the resting scene before the launch)
                T = np.eye(4); T[:3, :3], T[:3, 3] = R, p
                self.per.last[k] = T
            for i in range(5, 0, -1):                  # the resting scene, seen for half a second before the launch
                self.per.update(self._frame(-i * DT_PERCEPT))

    def _in_view(self, p) -> bool:
        """The point's projection lies inside the head image (12/2: the knock scenario's can started outside it)."""
        if not hasattr(self, "_KT"):
            v = head_view(self.world, self.cam)
            self._KT = (v["K"], np.linalg.inv(v["T_WC"]))
        K, T_CW = self._KT
        q = T_CW[:3, :3] @ np.asarray(p) + T_CW[:3, 3]
        if q[2] <= 0.05:
            return False
        u, v = K[0, 0] * q[0] / q[2] + K[0, 2], K[1, 1] * q[1] / q[2] + K[1, 2]
        return 0 <= u < VIEW[0] and 0 <= v < VIEW[1]

    def _frame(self, t: float) -> dict:
        f = head_view(self.world, self.cam, depth=True, rng=self.rng)
        f.update(t=t, support=self.support)
        return f

    def now(self) -> float:
        return max(self.t, self.busy_until)

    def observe(self):
        self.t += DT_PERCEPT
        self.world.step_to(self.t)
        if self.per is not None:
            return self._observe_gaussian()
        for k in self.world.ids:
            p, R = self.world.pose(k)
            if p[2] > -0.05 and self._in_view(p):      # on the table (a fallen object leaves the view) and in the image
                self.meas.append((self.t, k, p + self.rng.normal(0, POS_NOISE, 3) * [1, 1, 0.3], R))
        if self.images:
            self.views.append((self.t, self._shot()))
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
            T = np.eye(4); T[:3, :3] = f.R; T[:3, 3] = x[:3]
            label, o = self.things[k]
            seen = [(tm, pm) for (tm, kk, pm, _) in self.meas if kk == k and tm <= t_obs]
            objs.append(believed(k, label, T, np.eye(3) * np.radians(3) ** 2, motion_of_track(seen, t_obs, POS_NOISE),
                                 (x, P), o.geom, o.mass_range, o.friction_range, k == "g0"))
        b = SceneBelief(stamp=t_obs, objects=objs, supports=[self.support])
        V = self.views
        now_view = V[-1][1] if V else self._shot()
        return api.Obs(b, now_view["T_WC"], now_view["K"], image=lambda: now_view["bgr"],
                       earlier=lambda: (V[-4][1]["bgr"], V[-1][0] - V[-4][0]) if len(V) > 3 else None)

    def _observe_gaussian(self):
        """Perception runs on every frame, whether or not the method is busy with an earlier one (12/2: when it
        stopped while the method thought, the first belief after a decision had a velocity from before the gap
        and a position from after it, and the look back at an action under way read 'no harm' from that)."""
        self.buf = (self.buf + [self._frame(self.t)])[-8:]
        for f in self.buf:                             # every frame that is a frame age old by now, in order
            if self.fed < f["t"] <= self.t - FRAME_AGE + 1e-9:
                self.latest = (self.per.update(f), f)
                self.fed = f["t"]
        if self.t < self.busy_until or self.latest is None:
            return None
        b, f = self.latest
        B = list(self.buf)
        for o in b.objects:
            o.protected = o.id == "g0"
        return api.Obs(b, f["T_WC"], f["K"], image=lambda: B[-1]["bgr"],
                       earlier=lambda: (B[-4]["bgr"], B[-1]["t"] - B[-4]["t"]) if len(B) > 3 else None)

    def spent(self, seconds: float) -> None:
        self.busy_until = self.t + seconds

    def _shot(self) -> dict:
        if self.rv is None:
            return head_view(self.world, self.cam)
        w = self.world
        self.rv.sync(w, hand=(w.hand_arm, w.hand_point(w.d.time)) if w._hand is not None else None)
        return head_view(self.rv, self.cam)

    def act(self, action, method=None) -> None:
        if action.skill == "HAND":                     # one step of a steered hand
            self.world.hand(action, self.robot, at=self.busy_until)
            return
        # the command leaves when the method has finished computing; until then the world runs on, frame by frame
        # (12/2: jumping the world ahead to that moment here made the frames in between show one frozen scene,
        # and the tracker read the can as stopped)
        self.world.act(action, self.robot, at=self.busy_until)

    def cancel(self) -> None:
        self.world.cancel(at=self.busy_until)

    def finish(self, scenario: str, acted) -> dict:
        self.world.step_to(self.seconds + 0.5)
        out = self.world.outcome()
        return {"outcome": out, "success": api.success(scenario, out, acted, self.harmful)}
