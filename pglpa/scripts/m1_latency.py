"""M1 (plan §2, §8): measure every stage of the latency budget and write the table.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/m1_latency.py [--arm]    (--arm: the arm moves; only with
                                                                                 someone watching)
Stages: frame (robot -> workstation, and the frame's age when it arrives), perception (AprilTag on the frame),
graph, Stage I (N samples x the candidates of a rolling-object scene), LLM arbitration, and with --arm the arm's
command-to-motion-start and reach times. -> ~/pglpa_trials/m1_latency_<time>.json + a markdown table on stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import graph, llm, skills, stage1, stage2, timing      # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception, ObjectSpec  # noqa: E402
from pglpa.types import CollisionProxy, ObjectBelief, SceneBelief, SupportSurface  # noqa: E402

BUDGET = {"frame": None, "perception+graph": 0.1, "stage1": 0.45, "llm": (1.0, 2.0), "arm": (0.5, 1.5)}


def stats(v):
    v = np.asarray(v, float)
    return {"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def scene():
    table = SupportSurface("table", np.array([[0, 0], [1.2, 0], [1.2, 0.6], [0, 0.6]], float))
    T = np.eye(4); T[:3, 3] = [0.3, 0.12, 0.025]
    cov = np.diag([0.005 ** 2] * 3 + [np.radians(2) ** 2] * 3 + [0.03 ** 2] * 3 + [0.1 ** 2] * 3)
    ph = llm.physics_ranges("egg")
    o = ObjectBelief("egg", "egg", T, np.r_[0.35, 0, 0, 0, 0, 0], cov, CollisionProxy("sphere", (0.025,)),
                     tuple(ph["mass"]), tuple(ph["friction"]))
    # the robot beside the path at the table's side edge (README finding 3)
    Tb = np.eye(4); Tb[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]; Tb[:3, 3] = [1.0, -0.2, -0.75]
    robot = skills.RobotPose.from_mount(Tb, {"left": (0.071, 0.221, 0.752), "right": (0.071, -0.221, 0.752)},
                                        {"left": np.array([0.22, 0.2, 0.85]), "right": np.array([0.22, -0.2, 0.85])})
    return SceneBelief(0.0, [o], [table]), robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--arm", action="store_true")
    a = ap.parse_args()
    out = {"when": time.strftime("%Y-%m-%d %H:%M:%S")}
    from xlerobot_api import client
    r = client.XLeRobot()
    out["clock_offset"] = timing.sync_pi()
    # 1. frames: transfer time and age at arrival (the Pi stamps the colour exposure)
    dt, age, frames = [], [], []
    for _ in range(a.frames):
        t0 = time.time(); f = r.rgbdt(640); t1 = time.time()
        f["t"] = timing.pi_to_ws(f["t"])                 # 11/29: the Pi's clock is 65 ms behind despite NTP
        dt.append(t1 - t0); age.append(t1 - f["t"]); frames.append(f)
    out["frame_request"] = stats(dt)
    out["frame_age_at_arrival"] = stats(age)
    # 2. perception: AprilTag detection + pose on those frames (no tags needed to time the detector)
    P = AprilTagPerception({10: ObjectSpec("egg", CollisionProxy("sphere", (0.025,)), 0.03)})
    pt = []
    for f in frames:
        t0 = time.perf_counter(); P.update(f); pt.append(time.perf_counter() - t0)
    out["perception_apriltag"] = stats(pt)
    # 3-4. graph and Stage I on a rolling-egg scene
    b, robot = scene()
    W = graph.Weights(ask=llm.vulnerability); graph.risk_graph(b, W)          # warm the weight cache
    gt, st, nc = [], [], []
    for k in range(10):
        t0 = time.perf_counter(); g = graph.risk_graph(b, W); gt.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); s = stage1.screen(b, g, W, robot, seed=k); st.append(time.perf_counter() - t0)
        nc.append(len(s.candidates))
    out["graph"] = stats(gt)
    out["stage1"] = {**stats(st), "candidates": int(np.median(nc)), "samples": stage1.N_SAMPLES}
    # 5. LLM arbitration on that scene
    lt = []
    for _ in range(8):
        d, rec = llm.arbitrate(b, g, s); lt.append(rec["latency_s"])
    out["llm_arbitrate"] = {**stats(lt), "model": llm.MODEL}
    # 6. Stage II: one CEM iteration's time (the budget decides how many fit)
    it = []
    for k in range(3):
        a0 = s.candidates[0][0] if s.candidates else None
        if a0 is None:
            break
        _, rec = stage2.synthesize(a0, [], b, g, W, robot, s.tau, seed_rng=k, max_s=0.01)
        it += [i["seconds"] for i in rec["iterations"]]
    if it:
        out["stage2_iteration"] = stats(it)
    if a.arm:
        out["arm"] = measure_arm(r)
    p = Path.home() / "pglpa_trials" / f"m1_latency_{time.strftime('%m%d_%H%M%S')}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"| stage | median (s) | p90 (s) | budget (s) |\n|---|---|---|---|")
    for k, bud in (("frame_request", "-"), ("frame_age_at_arrival", "-"), ("perception_apriltag", "0.1 (with graph)"),
                   ("graph", "0.1 (with perception)"), ("stage1", "0.3"), ("llm_arbitrate", "1-2"),
                   ("stage2_iteration", "0.3 (all iterations)"), ("arm", "0.5-1.5")):
        if k in out and "median" in out[k]:
            print(f"| {k} | {out[k]['median']:.3f} | {out[k]['p90']:.3f} | {bud} |")
    print(p)


def measure_arm(r) -> dict:
    """The right arm's command-to-first-motion and reach time for a 10 cm move from its current pose and back.
    Only run with someone watching (plan + the user's rule: no arm motion unattended)."""
    st = r.state()["groups"]["right_arm"]
    q0 = {k: float(v) for k, v in st.items() if k != "gripper"}
    q1 = dict(q0, shoulder_pan=q0["shoulder_pan"] + 10.0)
    res = {}
    for name, q in (("out", q1), ("back", q0)):
        t0 = time.time()
        r._call("POST", "/arm/right", {**q, "wait": False})
        start = None
        while time.time() - t0 < 5:
            now = r.state()["groups"]["right_arm"]
            if start is None and abs(now["shoulder_pan"] - st["shoulder_pan"]) > 0.5 and name == "out":
                start = time.time() - t0
            if abs(now["shoulder_pan"] - q["shoulder_pan"]) < 1.0:
                res[name] = {"start_s": start, "reach_s": time.time() - t0}
                break
            time.sleep(0.01)
    return res


if __name__ == "__main__":
    main()
