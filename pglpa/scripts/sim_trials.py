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
S2_BOTTLE = (0.22, -0.16)  # W: where S2 stands the bottle, 14 cm in from the edge (12/1: at 5 cm the can's path ran
                           # along the edge and every method guarded the fall instead of the knock)
ROBOT_FWD = {"S2": 0.12}   # m toward the table: S2's robot stands at the edge as on 11/30 (no fall to leave room for),
                           # so the right arm reaches the bottle's side of the table (from 12 cm back only y < -0.24)
POS_NOISE = 0.006         # m, the Gaussian tracker's position jitter (12/1 push 4)
TRUE_MASS = {"can": 0.30, "bottle": 0.40}
METHODS = ("pglpa_full", "pglpa_stage1", "llm_graph", "reactive_ttc", "vlm_direct")
SEED_OF = {"S1": 1, "S2": 2, "S3": 3, "S4": 4, "S1L": 5}
ABLATIONS = {"no_trigger": {"graph_trigger": False}, "n1": {"n_samples": 1}, "no_reflex": {"reflex": False},   # Table IV
             "n4": {"n_samples": 4}, "n8": {"n_samples": 8}, "n16": {"n_samples": 16}}     # the sample sweep
STAGE1_S = {}             # method -> Stage I's running mean time, carried from trial to trial: on the robot the planner
                          # is one long-running process, so its estimate of its own delay is warm, not the 0.45 s prior
# arbitration forced (no reflex) for the two reduced variants too: the only setting where the language model's choice
# with / without rollout descriptors, and Stage II, can differ (12/1: in every scenario every intervention was a reflex)
ARB = {"stage1_arb": "pglpa_stage1", "graph_arb": "llm_graph"}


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


def launch(scen: str, rng, can, bottle, support) -> dict:
    """Start pose, velocity and the launched object's label for one trial of a scenario (W, the table frame)."""
    edge_y = float(support.polygon[:, 1].min())                  # the drop edge, on the robot's side
    if scen in ("S1", "S1L", "S4"):
        # S4: where the edge is just beyond the right arm (x 0.62-0.72; it reaches the edge up to x ~0.59): one
        # 0.15 m base step brings it in. The base is slow (0.1 m/s), so the can is too: tau 4-6 s
        x0 = rng.uniform(0.62, 0.72) if scen == "S4" else rng.uniform(0.24, 0.40)
        y0 = rng.uniform(-0.02, 0.05)
        # S1L, the slow tier of S1 (12/1): in S1/S2/S4 every intervention was a reflex (no time to ask), so nothing
        # there tells the full method from its ablations; with 4-6 s to the edge and the can in reach there is time
        tau = rng.uniform(1.5, 3.5) if scen == "S1" else rng.uniform(4.0, 6.0)
        head = np.radians(-90 + rng.uniform(-10, 10))
        v = (y0 - edge_y) / tau / max(0.3, -np.sin(head))
        return {"p": [x0, y0], "v": [v * np.cos(head), v * np.sin(head)], "label": can.label, "tau_nom": tau}
    if scen == "S2":
        # the glass bottle stands near the robot's edge (S2_BOTTLE), inside the arm's reach: where it rested for the
        # scene model (y -0.11) the can's whole path ran 45 cm from the shoulder, beyond its 36 cm (12/1 sim)
        b = np.r_[S2_BOTTLE, 0.0]
        # 12/1: from 35-50 cm in 1.5-2.5 s every method was too late (sees the motion ~0.5-1 s, the arm needs ~1.2 s):
        # the can starts 45-55 cm off at a knock's speed (V_HARM 0.1 m/s and up), arriving in ~2-3.5 s
        x0, y0 = b[0] + rng.uniform(0.45, 0.55), b[1] + rng.uniform(-0.03, 0.03)
        d = np.array([b[0] - x0, b[1] - y0]); dist = np.linalg.norm(d) - 0.09
        speed = rng.uniform(0.13, 0.20)
        tau = dist / speed
        v = d / np.linalg.norm(d) * speed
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
        # what the head camera would show (VLM-direct's input): a light table on a dark floor, a silver can, a brown
        # bottle, bright light. (12/1: everything was the default dark grey / red and the table edge could not be
        # seen, so the baseline's 'nothing is in danger' said nothing about the baseline.) Looks only, no physics.
        for name, rgba in (("table", (0.80, 0.68, 0.50, 1)), ("floor", (0.18, 0.20, 0.24, 1)),
                           ("g_g1", (0.78, 0.80, 0.82, 1)), ("g_g0", (0.36, 0.20, 0.10, 1))):
            self.m.geom_rgba[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)] = rgba
        self.m.vis.headlight.ambient[:] = 0.45
        self.m.vis.headlight.diffuse[:] = 0.75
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

    def vel(self, k):
        return self.d.body(k).cvel[3:].copy()          # linear (rotation-centred; enough for a log)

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
    pipe = pipeline.PGLPA(robot, method="pglpa_full" if method in ABLATIONS else ARB[method] if method in ARB
                          else method if method.startswith("pglpa") or method == "llm_graph" else "pglpa_stage1",
                          **({"reflex": False} if method in ARB else ABLATIONS.get(method, {})))
    pipe.stage1_s = STAGE1_S.get(method, pipe.stage1_s)
    filt = {"g1": CVFilter(q_acc=Q_ACC, r_pos=POS_NOISE), "g0": CVFilter(q_acc=Q_ACC, r_pos=POS_NOISE)}
    meas = []                                      # (t, id, p, R) noisy sightings
    views = []                                     # (t, bgr): head frames, kept for vlm_direct2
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
        if method == "vlm_direct2":                # the head's frames as they come, for the two-frame variant
            views.append((t, render_head(world, cam)))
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
        elif method == "vlm_direct2" and len(views) > 3:
            res = baselines.vlm_direct({"bgr": views[-1][1], "K": np.asarray(cam["K"])}, np.asarray(cam["T_WC"]),
                                       robot, b, prev={"bgr": views[-4][1], "dt": views[-1][0] - views[-4][0]})
        elif method.startswith("vlm_direct"):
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
                     "base_dy": res.action.params.get("base_dy", 0.0), "reason": res.decision.reason,
                     "params": res.action.params, "t_exec": res.action.t_exec,
                     "belief": {o.id: {"p": o.p.tolist(), "v": o.twist_W[:3].tolist()} for o in b.objects},
                     "truth_v": world.vel("g1").tolist()}
            scr = getattr(res, "screen", None)
            if scr is not None:
                acted.update(p_null=scr.p_null, tau=scr.tau,
                             p_harm=[o.p_harm for a, o in scr.candidates if a is res.action] or None)
    world.step_to(T_end + 0.5)
    p, _ = world.pose("g1")
    fell = p[2] < -0.05
    out = {"fell": bool(fell), "touched_bottle": world.touched}
    success = {"S1": not fell, "S1L": not fell, "S4": not fell, "S2": not world.touched, "S3": acted is None}[scen]
    STAGE1_S[method] = pipe.stage1_s
    return {"scenario": scen, "method": method, "launch": L, "acted": acted, "outcome": out, "success": success,
            "decisions": decisions,
            "calls": pipe.calls if method not in ("reactive_ttc", "vlm_direct", "vlm_direct2") else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--scenarios", default="S1,S2,S3,S4")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--robot", type=Path, default=Path.home() / "pglpa_trials" / "robot_pose_1201.json")
    ap.add_argument("--out", type=Path, default=Path.home() / "pglpa_trials" / "sim_1201")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ready", action="store_true", help="hands start hovering over the edge, not folded")
    a = ap.parse_args()
    model = SceneModel.load(a.model)
    robot, cam = load_robot(a.robot)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "trials.jsonl", "a")
    table = {}
    for scen in a.scenarios.split(","):
        rng = np.random.default_rng(a.seed + SEED_OF[scen] * 1000)   # str hash() differs per process
        launches = [launch(scen, rng, model.objects["g1"], model.objects["g0"],
                           SupportSurface("table", np.asarray(scene_config.TABLE.support_W, float), 0.0))
                    for _ in range(a.n)]
        robot, cam = load_robot(a.robot, ROBOT_FWD.get(scen, 0.0), a.ready)
        for method in a.methods.split(","):
            for i, L in enumerate(launches):       # every method meets the same launches
                r = run_trial(scen, method, L, model, robot, cam, np.random.default_rng(1000 + i + 7919 * a.seed))
                log.write(json.dumps(to_jsonable(r)) + "\n"); log.flush()
                table.setdefault((scen, method), []).append(r["success"])
                print(scen, method, i, "acted" if r["acted"] else "-", (r["acted"] or {}).get("path", ""),
                      r["outcome"], "OK" if r["success"] else "FAIL", flush=True)
    print("\n| scenario | method | success |")
    for (s, m), v in table.items():
        print(f"| {s} | {m} | {sum(v)}/{len(v)} |")


if __name__ == "__main__":
    main()
