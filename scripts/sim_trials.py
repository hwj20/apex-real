"""Closed-loop trials in simulation before the robot (12/1): every scenario (S1 fall, S2 collision, S3 benign, S4 out of
reach) and method, on the real setup's numbers — the table survey, the scene model's objects, the robot where it
stands now (robot_pose_1201.json). The true world is MuJoCo; the method sees it the way it sees the real one: noisy
positions at the depth rate through the same constant-velocity filter, a frame age, and its own compute time
(a decision is only in effect once computed; ticks that arrive meanwhile are skipped, as live). Its action moves
the same arm/base bodies the rollouts use. VLM-direct sees the scene drawn from the head camera.

    MUJOCO_GL=egl PYTHONPATH=~/Documents/personal/pglpa $PY scripts/sim_trials.py [--n 3] [--scenarios S1,S2,S3,S4]
        [--methods pglpa_full,...] [--out ~/pglpa_trials/sim_1201]
-> one JSON line per trial (scenario, method, launch, acted, outcome, success) and a table per scenario x method.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import baselines, pipeline, scene_config, skills                     # noqa: E402
from pglpa.perception.apriltag import CVFilter                                   # noqa: E402
from pglpa.perception.gaussian import Q_ACC, SceneModel                          # noqa: E402
from pglpa.sim import rollout                                                    # noqa: E402
from pglpa.types import ObjectBelief, SceneBelief, SupportSurface, to_jsonable   # noqa: E402

DT_PERCEPT = 0.1          # s between depth frames (the head's measured ~10 Hz)
FRAME_AGE = 0.25          # s from exposure to the belief (M1, 11/29)
S2_BOTTLE = (0.25, -0.25)  # W: where S2 stands the bottle (in reach of the right arm; the real setup does the same)
POS_NOISE = 0.006         # m, the Gaussian tracker's position jitter (12/1 push 4)
TRUE_MASS = {"can": 0.30, "bottle": 0.40}
METHODS = ("pglpa_full", "pglpa_stage1", "llm_graph", "reactive_ttc", "vlm_direct")


def load_robot(p: Path) -> skills.RobotPose:
    j = json.loads(p.read_text())
    return skills.RobotPose(np.array(j["T_W_body"]), {k: np.array(v) for k, v in j["shoulders_W"].items()},
                            {k: np.array(v) for k, v in j["rest_W"].items()}), j


def lying_R(axis_xy) -> np.ndarray:
    ax = np.r_[axis_xy, 0.0]; ax /= np.linalg.norm(ax)
    up = np.array([0, 0, 1.0])
    return np.column_stack([up, np.cross(ax, up), ax])         # the proxy frame of a lying cylinder (axis = z)


def launch(scen: str, rng, can, bottle, support) -> dict:
    """Start pose, velocity and the launched object's label for one trial of a scenario (W, the table frame)."""
    edge_y = float(support.polygon[:, 1].min())                  # the drop edge, on the robot's side
    if scen in ("S1", "S4"):
        # S4: where the edge is just beyond the right arm (x 0.62-0.72; it reaches the edge up to x ~0.59): one
        # 0.15 m base step brings it in. The base is slow (0.1 m/s), so the can is too: tau 4-6 s
        x0 = rng.uniform(0.24, 0.40) if scen == "S1" else rng.uniform(0.62, 0.72)
        y0 = rng.uniform(-0.02, 0.05)
        tau = rng.uniform(1.5, 3.5) if scen == "S1" else rng.uniform(4.0, 6.0)
        head = np.radians(-90 + rng.uniform(-10, 10))
        v = (y0 - edge_y) / tau / max(0.3, -np.sin(head))
        return {"p": [x0, y0], "v": [v * np.cos(head), v * np.sin(head)], "label": can.label, "tau_nom": tau}
    if scen == "S2":
        # the glass bottle stands near the robot's edge (S2_BOTTLE), inside the arm's reach: where it rested for the
        # scene model (y -0.11) the can's whole path ran 45 cm from the shoulder, beyond its 36 cm (12/1 sim)
        b = np.r_[S2_BOTTLE, 0.0]
        x0, y0 = b[0] + rng.uniform(0.35, 0.50), b[1] + rng.uniform(-0.03, 0.03)
        tau = rng.uniform(1.5, 2.5)          # a knock is harm above V_HARM 0.1 m/s: 0.13-0.27 m/s
        d = np.array([b[0] - x0, b[1] - y0]); dist = np.linalg.norm(d) - 0.09
        v = d / np.linalg.norm(d) * dist / tau
        return {"p": [x0, y0], "v": v.tolist(), "label": can.label, "tau_nom": tau, "bottle_xy": list(S2_BOTTLE)}
    # S3, benign: half kinematic (it rolls along the edge and passes nothing), half semantic (a soft toy goes off)
    if rng.uniform() < 0.5:
        x0, y0 = rng.uniform(0.25, 0.35), rng.uniform(-0.20, -0.15)
        return {"p": [x0, y0], "v": [rng.uniform(0.10, 0.20), 0.0], "label": can.label, "tau_nom": None,
                "kind": "passes by"}
    x0, y0 = rng.uniform(0.24, 0.40), rng.uniform(-0.02, 0.05)
    tau = rng.uniform(1.5, 3.5)
    return {"p": [x0, y0], "v": [0.0, -(y0 - edge_y) / tau], "label": "plush toy", "tau_nom": tau,
            "kind": "harmless thing falls"}


class World:
    """The true scene in MuJoCo, with every robot body the methods may use parked until an action moves it."""

    def __init__(self, can, bottle, support, L: dict, robot_bodies):
        v = np.r_[L["v"], 0.0]
        R = lying_R(np.array([-L["v"][1], L["v"][0]]))           # axis across the motion: it rolls
        r = can.geom.size[0]
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [L["p"][0], L["p"][1], r]
        self.can_b = ObjectBelief("g1", L["label"], T, np.r_[v, 0, 0, 0], np.zeros((12, 12)), can.geom,
                                  (TRUE_MASS["can"],) * 2, (0.3, 0.3))
        Tb = bottle.T_rest.copy()
        if L.get("bottle_xy") is not None:
            Tb[:2, 3] = L["bottle_xy"]
        self.bottle_b = ObjectBelief("g0", bottle.label, Tb, np.zeros(6), np.zeros((12, 12)),
                                     bottle.geom, (TRUE_MASS["bottle"],) * 2, (0.4, 0.4), protected=True)
        truth = SceneBelief(stamp=0.0, objects=[self.can_b, self.bottle_b], supports=[support])
        self.bodies = {b.name: b for b in robot_bodies}
        self.m = mujoco.MjModel.from_xml_string(rollout.build_xml(truth, ["g1", "g0"], list(self.bodies.values())))
        for k, mass in (("g1", TRUE_MASS["can"]), ("g0", TRUE_MASS["bottle"])):
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, k)
            self.m.body_inertia[bid] *= mass / self.m.body_mass[bid]; self.m.body_mass[bid] = mass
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


def run_trial(scen, method, L, model, robot, cam, rng, horizon_pad=1.5):
    can, bottle = model.objects["g1"], model.objects["g0"]
    support = SupportSurface("table", np.asarray(scene_config.TABLE.support_W, float), 0.0)
    world = World(can, bottle, support, L, all_robot_bodies(robot))
    pipe = pipeline.PGLPA(robot, method=method if method.startswith("pglpa") or method == "llm_graph" else "pglpa_stage1")
    filt = {"g1": CVFilter(q_acc=Q_ACC, r_pos=POS_NOISE), "g0": CVFilter(q_acc=Q_ACC, r_pos=POS_NOISE)}
    meas = []                                      # (t, id, p, R) noisy sightings
    T_end = (L["tau_nom"] or 3.0) + horizon_pad
    busy_until, acted, t = 0.0, None, 0.0
    decisions = []
    labels = {"g1": L["label"], "g0": bottle.label}
    while t < T_end:
        t += DT_PERCEPT
        world.step_to(t)
        for k in ("g1", "g0"):
            p, R = world.pose(k)
            if p[2] > -0.05:                       # on the table (a fallen object leaves the view)
                meas.append((t, k, p + rng.normal(0, POS_NOISE, 3) * [1, 1, 0.3], R))
        if acted is not None or t < busy_until:
            continue
        t_obs = t - FRAME_AGE                      # what the robot knows now: sightings up to FRAME_AGE ago
        objs = []
        for k, f in filt.items():
            for (tm, kk, p, R) in [m for m in meas if m[1] == k and (f.t is None or m[0] > f.t) and m[0] <= t_obs]:
                f.update(p, R, tm)
            if f.t is None or t_obs - f.t > 1.0:
                continue
            x, P = f.predict_to(t_obs)
            cov = np.zeros((12, 12)); cov[:3, :3], cov[6:9, 6:9] = P[:3, :3], P[3:, 3:]
            cov[3:6, 3:6] = np.eye(3) * np.radians(3) ** 2; cov[9:, 9:] = np.eye(3) * 0.5 ** 2
            T = np.eye(4); T[:3, :3] = f.R; T[:3, 3] = x[:3]
            o = model.objects[k]
            objs.append(ObjectBelief(k, labels[k], T, np.r_[x[3:], 0, 0, 0], cov, o.geom, o.mass_range,
                                     o.friction_range, protected=(k == "g0")))
        b = SceneBelief(stamp=t_obs, objects=objs, supports=[support])
        w0 = time.perf_counter()
        if method == "reactive_ttc":
            res = pipeline.reactive_ttc(b, robot)
        elif method == "vlm_direct":
            res = baselines.vlm_direct({"bgr": render_head(world, cam), "K": np.asarray(cam["K"])},
                                       np.asarray(cam["T_WC"]), robot, b)
        else:
            res = pipe.step(b)
        compute = time.perf_counter() - w0
        busy_until = t + compute
        if res.decision is not None and res.decision.path != "dismiss_graph":
            decisions.append({"t": round(t, 2), "path": res.decision.path, "reason": res.decision.reason[:160],
                              "compute": round(compute, 2),
                              "n_cand": len(res.screen.candidates) if getattr(res, "screen", None) else None})
        if res.action is not None:
            world.step_to(t + compute)             # the world moves on while it computes
            world.act(res.action, robot)
            acted = {"t": t + compute, "path": res.decision.path, "skill": res.action.skill, "arm": res.action.arm,
                     "base_dy": res.action.params.get("base_dy", 0.0), "reason": res.decision.reason}
    world.step_to(T_end + 0.5)
    p, _ = world.pose("g1")
    fell = p[2] < -0.05
    out = {"fell": bool(fell), "touched_bottle": world.touched}
    success = {"S1": not fell, "S4": not fell, "S2": not world.touched, "S3": acted is None}[scen]
    return {"scenario": scen, "method": method, "launch": L, "acted": acted, "outcome": out, "success": success,
            "decisions": decisions,
            "calls": pipe.calls if method not in ("reactive_ttc", "vlm_direct") else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--scenarios", default="S1,S2,S3,S4")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--robot", type=Path, default=Path.home() / "pglpa_trials" / "robot_pose_1201.json")
    ap.add_argument("--out", type=Path, default=Path.home() / "pglpa_trials" / "sim_1201")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    model = SceneModel.load(a.model)
    robot, cam = load_robot(a.robot)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "trials.jsonl", "a")
    table = {}
    for scen in a.scenarios.split(","):
        rng = np.random.default_rng(a.seed + hash(scen) % 1000)
        launches = [launch(scen, rng, model.objects["g1"], model.objects["g0"],
                           SupportSurface("table", np.asarray(scene_config.TABLE.support_W, float), 0.0))
                    for _ in range(a.n)]
        for method in a.methods.split(","):
            for i, L in enumerate(launches):       # every method meets the same launches
                r = run_trial(scen, method, L, model, robot, cam, np.random.default_rng(1000 + i))
                log.write(json.dumps(to_jsonable(r)) + "\n"); log.flush()
                table.setdefault((scen, method), []).append(r["success"])
                print(scen, method, i, "acted" if r["acted"] else "-", (r["acted"] or {}).get("path", ""),
                      r["outcome"], "OK" if r["success"] else "FAIL", flush=True)
    print("\n| scenario | method | success |")
    for (s, m), v in table.items():
        print(f"| {s} | {m} | {sum(v)}/{len(v)} |")


if __name__ == "__main__":
    main()
