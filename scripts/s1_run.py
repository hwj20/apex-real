"""M3 / S1 (plan §6 E2, §8): one live trial. The head camera's frames go through AprilTag perception, the PGLPA
pipeline decides, and with --arm the executor moves the arm with a re-check every perception tick. Everything is
logged per plan §7 into ~/pglpa_trials/trial_<id>/.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/s1_run.py --object "wooden block" --speed mid --rep 1 \\
        [--method pglpa_stage1] [--seconds 10] [--arm]

Without --arm (the default) nothing moves: the decision and the action are logged and printed (a dry run). --arm
only with someone watching. At the end it asks the operator for the outcome (outcome.json).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import gt, baselines, exec as X, graph, pipeline, scene_config, stage1     # noqa: E402
from pglpa.perception.apriltag import AprilTagPerception             # noqa: E402
from pglpa.sim import rollout                                        # noqa: E402
from pglpa.timing import now, pi_to_ws, sync_pi                      # noqa: E402
from pglpa.trial_log import Trial                                    # noqa: E402
from pglpa.types import to_jsonable                                  # noqa: E402

FAILURES = ("perception_lost", "prediction_wrong", "decision_wrong", "timeout", "execution_error", "new_harm")


def screen_record(scr) -> dict:
    return {"p_null": scr.p_null, "tau": scr.tau, "hazard": scr.hazard, "seconds": scr.seconds,
            "candidates": [{"action": to_jsonable(a), "outcome": to_jsonable(o)} for a, o in scr.candidates]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True, help="the scene model's id (g1) or name of the launched object")
    ap.add_argument("--speed", choices=("short", "mid", "long", "push"), required=True,
                    help="ramp slot, or push = launched by hand (the speed is measured by the GT camera)")
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--method", default="pglpa_stage1",
                    choices=("pglpa_full", "pglpa_stage1", "llm_graph", "reactive_ttc", "vlm_direct"))
    ap.add_argument("--no-trigger", action="store_true", help="E3: roll out every tick")
    ap.add_argument("--n", type=int, default=stage1.N_SAMPLES, help="E3: rollout samples (1 = no uncertainty)")
    ap.add_argument("--no-reflex", action="store_true", help="E3: always wait for the language model")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--arm", action="store_true", help="move the arm (only with someone watching)")
    ap.add_argument("--backend", choices=("apriltag", "gaussian"), default="gaussian",
                    help="robot perception; tags are ground truth only (12/1), apriltag = the offline oracle")
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--scenario", choices=("S1", "S2", "S3"), default="S1",
                    help="S1 fall prevention, S2 collision interception, S3 benign (doing nothing is right)")
    ap.add_argument("--gt", type=int, default=0, help="the ground-truth webcam: records the trial, labels its outcome")
    a = ap.parse_args()
    from xlerobot_api import client
    r = client.XLeRobot()
    if a.backend == "gaussian":
        from pglpa.perception.gaussian import GaussianPerception, SceneModel
        per = GaussianPerception(SceneModel.load(a.model), scene_config.TABLE)
    else:
        per = AprilTagPerception(scene_config.with_llm_physics(scene_config.OBJECTS), scene_config.TABLE)
    trial = Trial(None, scenario=a.scenario, object=a.object, speed=a.speed, rep=a.rep, method=a.method, backend=a.backend,
                  arm=a.arm, variant={"graph_trigger": not a.no_trigger, "n": a.n, "reflex": not a.no_reflex},
                  setup=scene_config.describe())
    state0 = r.state()
    pipe, robot, ex, acted, latest = None, None, None, None, {"b": None, "seen": None}
    timing = []

    def still_harmful():
        """On a new belief since the last call: does the do-nothing future still harm? None = no new tick yet."""
        b = latest["b"]
        if b is None or b is latest["seen"]:
            return None
        latest["seen"] = b
        sub = graph.risk_graph(b, pipe.weights)
        dyn = [x for x in sub.bodies if any(o.id == x for o in b.objects)]
        if not dyn:
            return False
        R = rollout.run(b, dyn, n=8, horizon=graph.HORIZON)
        p, _, _ = stage1._p_and_tau(R, pipe.weights, b)
        trial.append("exec.jsonl", {"t": now(), "recheck_p_null": p})
        return p >= stage1.ETA

    import threading
    stop, stats = threading.Event(), {}
    gtt = threading.Thread(target=gt.record, args=(a.gt, trial, stop, stats), daemon=True)
    gtt.start(); time.sleep(1.5)                       # the webcam's exposure settles
    off = sync_pi()                                    # the Pi stamps frames on its own clock (65 ms off on 11/29)
    trial.meta["clock_offset"] = off
    print(f"Pi clock offset {off * 1000:+.1f} ms", flush=True)
    print("GO: launch the object", flush=True)
    t_end = now() + a.seconds
    while now() < t_end:
        t_req = now()
        f = r.rgbdt(a.width)
        f["t"] = pi_to_ws(f["t"])
        timing.append({"stage": "frame", "t0": t_req, "t1": now(), "dt": now() - t_req, "age": now() - f["t"]})
        trial.frame(f)
        t0 = now()
        b = per.update(f)
        timing.append({"stage": "perception", "t0": t0, "t1": now(), "dt": now() - t0})
        if per.T_WC is None:
            continue
        if robot is None:
            robot = X.robot_pose(per.T_WC, tuple(f["head"]), state0)
            pipe = pipeline.PGLPA(robot, method=a.method if a.method.startswith("pglpa") or a.method == "llm_graph"
                                  else "pglpa_stage1", n_samples=a.n, reflex=not a.no_reflex,
                                  graph_trigger=not a.no_trigger)
            trial.meta["T_W_body"] = robot.T_W_body.tolist(); trial.write("meta.json", trial.meta)
        trial.append("beliefs.jsonl", b)
        latest["b"] = b
        if acted is not None:
            continue
        if a.method == "reactive_ttc":
            res = pipeline.reactive_ttc(b, robot)
        elif a.method == "vlm_direct":
            res = baselines.vlm_direct(f, per.T_WC, robot, b)
        else:
            res = pipe.step(b)
        if res.stage2_record is not None:
            trial.append("stage2.jsonl", {"stamp": b.stamp, **res.stage2_record})
        timing.extend(res.timing)
        trial.append("calls.jsonl", {"stamp": b.stamp, **(pipe.calls if pipe else {})})
        trial.append("graph.jsonl", {"stamp": b.stamp, "r_t": res.sub.r_t if res.sub else None,
                                     "edges": to_jsonable(res.sub.edges if res.sub else []),
                                     "decision": to_jsonable(res.decision)})
        if res.screen is not None:
            trial.append("stage1.jsonl", {"stamp": b.stamp, **screen_record(res.screen)})
        if res.llm_record is not None:
            trial.append("llm.jsonl", {**res.llm_record, "decision": to_jsonable(res.decision)})
        if res.action is not None:
            acted = {"stamp": b.stamp, "t": now(), "action": to_jsonable(res.action),
                     "decision": to_jsonable(res.decision), "frame_age": now() - b.stamp}
            trial.write("decision.json", acted)
            print("ACT", res.decision.path, res.action.skill, res.action.arm, res.decision.reason, flush=True)
            if a.arm:
                ex = X.Executor(r, log=lambda rec: trial.append("exec.jsonl", rec))
                ex.start(res.action, robot, still_harmful)
        elif res.decision.path != "dismiss_graph":
            print(res.decision.path, res.decision.reason, flush=True)
    if ex is not None:
        ex.thread.join(10)
        trial.write("exec_result.json", ex.result)
    trial.write("timing.json", timing)
    time.sleep(1.0)                                    # the fall, if any, finishes on camera
    stop.set(); gtt.join(5)
    trial.meta.update(**stats); trial.write("meta.json", trial.meta)
    try:                                               # 12/1: labelled from the ground-truth camera, no operator
        res = gt.outcome(trial.dir, a.object, a.model, scene_config.TABLE, a.scenario)
        if a.scenario == "S3":                         # benign: right = the robot did nothing
            res["success"] = acted is None
    except Exception as e:                             # noqa: BLE001 - keep the trial; label it later (e1_label)
        res = {"success": None, "error": f"{type(e).__name__}: {e}"}
    trial.write("outcome.json", {**res, "labelled_by": "gt_cam_auto", "t": time.time()})
    print(trial.dir, "acted" if acted else "no action", ex.result if ex else "", "| outcome:",
          res.get("event"), "success" if res.get("success") else "FAIL" if res.get("success") is False else "?")
    trial.close()


if __name__ == "__main__":
    main()
