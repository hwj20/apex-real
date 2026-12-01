"""Decisions replayed on recorded trials (12/1): every method and ablation decides on the same recorded stream, as it
would have live, with the robot still — for S3 (doing nothing is right: any action is a false intervention) and for
Table IV's variants (no graph trigger, one rollout sample, no reflex path). A method busy computing skips the frames
that arrive meanwhile, as the live loop does (its measured compute time, not wall time). No arm moves.

    PYTHONPATH=~/Documents/personal/pglpa $PY scripts/decide_replay.py [--model DIR] [--methods a,b] trial_dir ...
-> <trial>/decide_<method>.json: the first action (stamp, path, skill, reason), compute time, sim/LLM calls, frames.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "xlr"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pglpa import baselines, d415, exec as X, pipeline, scene_config      # noqa: E402
from pglpa.types import to_jsonable                                       # noqa: E402

VARIANTS = {                                   # name -> (method, PGLPA keyword args)
    "pglpa_full": ("pglpa_full", {}),
    "pglpa_stage1": ("pglpa_stage1", {}),
    "llm_graph": ("llm_graph", {}),
    "reactive_ttc": ("reactive_ttc", {}),
    "vlm_direct": ("vlm_direct", {}),
    "no_trigger": ("pglpa_full", {"graph_trigger": False}),
    "n1": ("pglpa_full", {"n_samples": 1}),
    "no_reflex": ("pglpa_full", {"reflex": False}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path.home() / "pglpa_trials" / "scene_model_1201")
    ap.add_argument("--methods", default=",".join(VARIANTS))
    ap.add_argument("trials", nargs="+", type=Path)
    a = ap.parse_args()
    from pglpa.perception.gaussian import GaussianPerception, SceneModel
    names = a.methods.split(",")
    for d in a.trials:
        rec = d415.Recording(d / "d415")
        per = GaussianPerception(SceneModel.load(a.model), scene_config.TABLE)
        state = {"busy": {n: -np.inf for n in names}, "acted": {}, "compute": {n: 0.0 for n in names},
                 "pipes": {}, "frames": 0, "log": {n: [] for n in names}}
        robot = None
        for f in rec.frames(with_depth=True):
            b = per.update(f)
            if per.T_WC is None:
                continue
            state["frames"] += 1
            if robot is None:
                robot = X.robot_pose(per.T_WC, tuple(f["head"]), {})
                for n in names:
                    m, kw = VARIANTS[n]
                    state["pipes"][n] = pipeline.PGLPA(robot, method=m if m.startswith("pglpa") or m == "llm_graph"
                                                       else "pglpa_stage1", **kw)
            for n in names:
                if n in state["acted"] or b.stamp < state["busy"][n]:
                    continue
                m, _ = VARIANTS[n]
                if m == "reactive_ttc":
                    res = pipeline.reactive_ttc(b, robot)
                elif m == "vlm_direct":
                    res = baselines.vlm_direct(f, per.T_WC, robot, b)
                else:
                    res = state["pipes"][n].step(b)
                dt = float(sum(r.get("dt", 0.0) for r in res.timing))
                state["compute"][n] += dt
                state["busy"][n] = b.stamp + dt
                if res.decision is not None and res.decision.path != "dismiss_graph":
                    state["log"][n].append({"stamp": b.stamp, "path": res.decision.path, "reason": res.decision.reason,
                                            "llm": res.llm_record and res.llm_record.get("parsed"),
                                            "n_candidates": len(res.screen.candidates) if res.screen else None})
                if res.action is not None:
                    state["acted"][n] = {"stamp": b.stamp, "ready": b.stamp + dt, "path": res.decision.path,
                                         "skill": res.action.skill, "arm": res.action.arm,
                                         "reason": res.decision.reason, "decision": to_jsonable(res.decision)}
        span = (rec.color[-1]["t"] - rec.color[0]["t"]) if len(rec) else 0.0
        for n in names:
            pipe = state["pipes"].get(n)
            out = {"method": n, "acted": state["acted"].get(n), "compute_s": state["compute"][n],
                   "decisions": state["log"][n],
                   "calls": pipe.calls if pipe and VARIANTS[n][0] not in ("reactive_ttc", "vlm_direct") else None,
                   "frames": state["frames"], "span_s": span}
            (d / f"decide_{n}.json").write_text(json.dumps(to_jsonable(out), indent=1))
        print(d.name, {n: (state["acted"][n]["path"] if n in state["acted"] else "-") for n in names})


if __name__ == "__main__":
    main()
